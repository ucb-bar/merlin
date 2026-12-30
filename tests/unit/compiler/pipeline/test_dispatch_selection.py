"""Exactness, bounded search, and whole-program acceptance through the public lowering API."""

import json
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.compiler.pipeline import lower, write
from merlin.compiler.placement import PlacementError
from merlin.compiler.placement.bounds import bounded_plan
from merlin.compiler.placement.experiment import DispatchRunner, compare_choices
from merlin.compiler.placement.policy import choose, fusion_activity
from merlin.compiler.placement.selection import comparisons
from merlin.contracts import load_design

ROOT = Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "tests/fixtures/frontend/int8"
DESIGN = load_design(ROOT / "examples/designs/gemmini/spec")
PLAN = {"schema": "merlin.plan", "placement": {"automatic": {}}}


def test_search_reports_float_reduction_even_without_a_placement_site():
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.pipeline import lower_prepared

    source = """module {
      func.func @forward(%input: tensor<2x5xf32>, %seed: tensor<2xf32>) -> tensor<2xf32> {
        %r = "linalg.reduce"(%input, %seed) <{dimensions = array<i64: 1>}> ({
        ^bb0(%x: f32, %acc: f32):
          %sum = arith.addf %x, %acc : f32
          linalg.yield %sum : f32
        }) : (tensor<2x5xf32>, tensor<2xf32>) -> tensor<2xf32>
        return %r : tensor<2xf32>
      }
    }"""
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    result = lower_prepared(prepared, [DESIGN], PLAN, outlined=True)
    assert not result.placement["sites"]
    reduction, = result.dispatch_search["host_reductions"]
    assert reduction["reason"] == "unmatched" and reduction["reduction_axes"] == [1]
    assert reduction["body"] == ["arith.addf", "linalg.yield"]


def test_retain_policy_anchors_ties_in_program_order_to_pack_the_capacity_tail():
    base = [{"id": str(i), "unit": "gemmini", "sites": [str(i)], "ops": [i], "signature": {}}
            for i in range(6)]
    groups = [
        {"id": key, "unit": "gemmini", "sites": [str(i) for i in indices], "ops": list(indices),
         "signature": {"parameters": {"retain": "rhs"}}}
        for key, indices in (("a_middle", range(1, 5)), ("b_first", range(4)), ("c_tail", range(4, 6)))
    ]
    assert choose([*base, *groups], [r["id"] for r in base], {"prefer": ["retain"]}) == ["b_first", "c_tail"]


@pytest.mark.parametrize("batch", [1, 3])
def test_batch_admission_is_separate_from_optional_readout(batch):
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region

    from merlin.compiler.frontend import ir
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.interface import structured
    from merlin.compiler.pipeline import lower_prepared
    from merlin.oot.repository import forms
    from merlin.oot.repository.manifest import PLACED, parse
    from merlin.oot.repository.scaffold import manifest_for

    inputs = [builtin.TensorType(builtin.i8, dims) for dims in ((batch, 3, 5), (batch, 5, 7))]
    block = Block(arg_types=inputs)
    value = structured.signed_dot(block, *block.args)
    block.add_op(func.ReturnOp(value))
    module = builtin.ModuleOp([func.FuncOp("forward", (inputs, [value.type]), Region(block))])
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))

    def compile_with(*accepts):
        raw = manifest_for(DESIGN.name, "xdsl", ["tile", "isa"], input=PLACED)
        manifest = parse({**raw, "accepts": list(accepts)})
        return lower_prepared(prepared, [DESIGN], PLAN, outlined=True,
                              supports_region=lambda region: forms.supports_region(manifest, region))

    rejected = compile_with("dispatch")
    assert rejected.placement["dispatches"] == 0
    assert "backend_capability" in rejected.placement["sites"][0]["why"]
    assert compile_with("dispatch", "dispatch_batched").placement["dispatches"] == 1


def test_grouped_scaled_form_can_cover_epilogues_the_backend_refuses_in_isolation():
    import numpy as np
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region

    from merlin.compiler.frontend import ir
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.interface import structured
    from merlin.compiler.pipeline import lower_prepared
    from merlin.compiler.placement.outlined import dispatches
    from merlin.oot.repository import forms
    from merlin.oot.repository.manifest import PLACED, parse
    from merlin.oot.repository.scaffold import manifest_for
    from merlin.verification import reference

    lhs, rhs = builtin.TensorType(builtin.i8, (3, 5)), builtin.TensorType(builtin.i8, (5, 7))
    block = Block(arg_types=[lhs, lhs, rhs])
    results = [structured.scaled_readout(block, structured.signed_dot(block, a, block.args[2]), 0.125)
               for a in block.args[:2]]
    block.add_op(func.ReturnOp(*results))
    module = builtin.ModuleOp([func.FuncOp("forward", ([lhs, lhs, rhs], [v.type for v in results]), Region(block))])
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))
    raw = manifest_for(DESIGN.name, "xdsl", ["tile", "isa"], input=PLACED)
    raw["accepts"] = ["dispatch", "dispatch_shared_scale"]
    manifest = parse(raw)
    result = lower_prepared(prepared, [DESIGN], PLAN, outlined=True,
                            supports_region=lambda region: forms.supports_region(manifest, region))
    catalog = result.dispatch_search
    group, = [row for row in catalog["alternatives"] if row["signature"].get("parameters", {}).get("retain") == "rhs"
              and "scale" in row["signature"]["parameters"]]
    assert len(group["sites"]) == 2 and len(group["outputs"]) == 2
    assert group["signature"]["output_types"] == ["tensor<3x7xi8>"] * 2
    assert any(refusal["code"] == "backend_capability" and "scale" in refusal["parameters"]
               and "retain" not in refusal["parameters"] for refusal in catalog["refusals"])
    requested = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["retain"]}}}}
    retained = lower_prepared(prepared, [DESIGN], requested, outlined=True,
                              supports_region=lambda region: forms.supports_region(manifest, region))
    device, = dispatches(ir.parse(retained.text))
    assert len(device.call.results) == 2
    rng = np.random.default_rng(19)
    inputs = [rng.integers(-4, 5, size=shape, dtype=np.int8) for shape in ((3, 5), (3, 5), (5, 7))]
    for got, want in zip(reference.evaluate(ir.parse(retained.text), inputs),
                         reference.evaluate(module, inputs), strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("case", ["scale", "relu", "different_scale", "different_relu", "anchor", "host_use"])
def test_stacked_readout_preserves_each_observable_product(case):
    import numpy as np
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region

    from merlin.compiler.frontend import ir
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.interface import structured
    from merlin.compiler.pipeline import lower_prepared
    from merlin.compiler.placement.outlined import dispatches
    from merlin.verification import reference

    lhs, rhs = builtin.TensorType(builtin.i8, (3, 5)), builtin.TensorType(builtin.i8, (5, 7))
    block = Block(arg_types=[lhs, lhs, rhs])
    results = []
    for i, a in enumerate(block.args[:2]):
        dot = structured.signed_dot(block, a, block.args[2])
        if i and case == "host_use":
            results.append(dot)
        value = structured.relu(block, dot) if case == "relu" or (i and case == "different_relu") else dot
        output = structured.scaled_readout(block, value, 0.125 if i and case == "different_scale" else 0.5)
        if i and case == "anchor":
            output.owner.attributes["prov.int8_conversion"] = builtin.IntegerAttr(0, builtin.i64)
        results.append(output)
    block.add_op(func.ReturnOp(*results))
    module = builtin.ModuleOp([func.FuncOp("forward", ([lhs, lhs, rhs], [v.type for v in results]), Region(block))])
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["row_stack"]}}}}
    result = lower_prepared(prepared, [DESIGN], plan, outlined=True)
    packed = case in {"scale", "relu"}
    rows = [r["signature"] for r in result.dispatch_search["alternatives"]
            if {"row_stack", "scale"} <= r["signature"].get("parameters", {}).keys()]
    assert len(rows) == int(packed)
    lowered = ir.parse(result.text)
    if packed:
        assert rows[0]["concat_bytes"] == {"lhs": 30, "rhs": 0}
        device, = dispatches(lowered)
        product, = device.projections()
        assert product.scale == 0.5 and product.relu == (case == "relu")
        assert device.call.results[0].type.get_shape() == (6, 7)
    # Include ties, both saturation limits, and different rows on each side of the split.
    inputs = [np.array([[1, 0, 0, 0, 0], [3, 0, 0, 0, 0], [127] * 5], dtype=np.int8)]
    inputs.extend([-inputs[0], np.tile(np.array([1, 3, -1, -3, 127, -128, 0], dtype=np.int8), (5, 1))])
    for got, want in zip(reference.evaluate(lowered, inputs), reference.evaluate(module, inputs), strict=True):
        np.testing.assert_array_equal(got, want)


def choices(names):
    rows = []
    for i, name in enumerate(names):
        for kind in ("host", "device"):
            rows.append(
                {
                    "id": name + kind,
                    "family": kind,
                    "sites": [name],
                    "ops": [i],
                    "inputs": [f"x{i}"],
                    "outputs": [f"y{i}"],
                }
            )
    return rows


def test_repeated_regions_get_one_comparison_and_a_separate_composition_gate():
    names = ["a", "b"]
    baseline = ["adevice", "bdevice"]
    components = comparisons(names, choices(names), baseline, 64)
    assert len({c["class"] for c in components}) == 1

    def measure(ids):
        host = sum(name.endswith("host") for name in ids)
        return {"cycles": [100, 80, 110][host]}

    selected, report = compare_choices(components, baseline, measure, 1, 3)
    assert selected == baseline
    assert len(report["comparisons"]) == 1
    assert report["comparisons"][0]["median_ratio"] == 0.8
    assert report["confirmation"]["median_ratio"] == 1.1


def test_overlapping_pairs_have_only_disjoint_covers_and_baseline_survives_the_budget():
    names = ["a", "b", "c"]
    rows = choices(names)[::2]
    for i in range(2):
        rows.append(
            {
                "id": f"pair{i}",
                "family": "pair",
                "sites": names[i : i + 2],
                "ops": [i, i + 1],
                "inputs": [],
                "outputs": [],
            }
        )
    baseline = [name + "host" for name in names]
    (component,) = comparisons(names, rows, baseline, 64)
    assert sorted(map(len, component["options"].values())) == [2, 2, 3]
    (limited,) = comparisons(names, rows, baseline, 1)
    assert not limited["complete_for_candidates"]
    assert limited["total_covers"] == component["total_covers"] == 3
    rows[0]["ops"].append(1)
    conflict, = comparisons(names, rows, baseline, 1)
    assert conflict["total_covers"] is None
    assert list(limited["options"].values()) == [baseline]


def test_transition_cost_and_missing_bounds():
    comps = [{"options": {"H": [], "D": []}, "baseline": "H"} for _ in range(2)]
    model = {"schema": "merlin.dispatch_serial_costs.v1", "evidence_sha256": "f" * 64, "terms": []}
    for i in range(2):
        model["terms"].append(
            {
                "components": [i],
                "entries": [{"options": ["H"], "cycles": [8, 8]}, {"options": ["D"], "cycles": [4, 4]}],
            }
        )
    transition = {
        "components": [0, 1],
        "entries": [
            {"options": [a, b], "cycles": [v, v]}
            for a, b, v in [("H", "H", 0), ("D", "D", 0), ("H", "D", 20), ("D", "H", 20)]
        ],
    }
    model["terms"].append(transition)
    best = bounded_plan(comps, model)
    assert best["options"] == ["D", "D"] and best["gap_cycles"] == 0 and best["pruned"]
    transition["entries"].pop(1)
    result = bounded_plan(comps, model)
    assert result["options"] == ["H", "H"] and result["gap_cycles"] == 8
    model["max_states"] = 1
    assert not bounded_plan(comps, model)["exhausted"]


def test_runner_protocol_checked_module_selection_and_digest_pinned_replay(tmp_path):
    # Synthetic counter to exercise both branches of the protocol, not a device measurement.
    runner = tmp_path / "counter"
    runner.write_text("""#!/usr/bin/env python3
import json,sys
from pathlib import Path
r=json.loads(Path(sys.argv[1]).read_text())
assert r["scope"] == "whole_program" and r["normalized"]["weight_layouts"] is not None
assert Path(r["interface"]).is_file()
print(json.dumps(dict(schema="merlin.dispatch_measurement.v1", trial_sha256=r["trial_sha256"],
                      exact=True, context_sha256="a"*64, cycles=1 + len(r["regions"]))))
""")
    runner.chmod(0o755)
    results = lower(FIXTURE, [DESIGN], PLAN, dispatch_runner=DispatchRunner(runner, budget=8, repeats=1))
    (result,) = results
    study = result.dispatch_search
    assert study["status"] == "confirmed_on_runner" and study["selected"] != study["baseline"]
    assert result.record["check"]["final"]["ok"]
    write(results, tmp_path / "out", PLAN)
    replay = json.loads((tmp_path / "out/selected-plan.json").read_text())
    (same,) = lower(FIXTURE, [DESIGN], replay)
    assert same.text == result.text and same.dispatch_search["status"] == "replayed"
    selections = result.dispatch_search["selected"]
    components = result.dispatch_search["components"]
    requested = {comp["sites"][0]: option for comp in components for option, ids in comp["options"].items()
                 if option != comp["baseline"] and set(ids) <= set(selections)}
    assert requested
    compact = {"schema": "merlin.plan", "placement": {"automatic": {"covers": {study["program_key"]: requested}}}}
    (sparse,) = lower(FIXTURE, [DESIGN], compact)
    assert sparse.text == result.text
    write([sparse], tmp_path / "compact", compact)
    (stored,) = lower(FIXTURE, [DESIGN], tmp_path / "compact/selected-plan.json")
    assert stored.text == result.text
    requested["missing_site"] = "missing_option"
    with raises(PlacementError, contains="unknown dispatch cover"):
        lower(FIXTURE, [DESIGN], compact)
    replay["placement"]["automatic"]["selections"] = {"stale": study["selected"]}
    with raises(PlacementError, contains="matching pinned program"):
        lower(FIXTURE, [DESIGN], replay)
    replay["placement"]["automatic"]["unmatched"] = "default"
    (fallback,) = lower(FIXTURE, [DESIGN], replay)
    assert fallback.dispatch_search["selected"] == study["baseline"]
    assert fallback.record["check"]["final"]["ok"]


def test_runner_refusals_preserve_the_baseline():
    from merlin.compiler.placement.experiment import TrialUnavailable

    baseline = ["adevice"]
    cs = comparisons(["a"], choices(["a"]), baseline, 64)

    def measure(ids):
        if ids != baseline:
            raise TrialUnavailable("backend has no executable for this alternative")
        return {"cycles": 23}

    ids, receipt = compare_choices(cs, baseline, measure, 8, 1)
    assert ids == baseline and "no executable" in receipt["comparisons"][0]["refusal"]


def test_device_first_prioritizes_coverage_then_consolidation_without_promoting_a_candidate():
    alternatives = {
        "incumbent": {"unit": "device", "ops": [0]},
        "host": {"unit": "host", "ops": [0]},
        "fused": {"unit": "device", "ops": [0, 1]},
        "split": {"unit": "device", "ops": [1]},
    }
    component = {
        "class": "example",
        "sites": ["a"],
        "baseline": "current",
        "options": {"current": ["incumbent"], "host-only": ["host"],
                    "split": ["incumbent", "split"], "fuse": ["fused"]},
        "complete_for_candidates": True,
    }
    selected, report = compare_choices(
        [component], ["incumbent"], None, 0, 1, alternatives=alternatives, priority="device_first"
    )
    assert selected == ["incumbent"]
    assert [row["option"] for row in report["trial_queue"]] == ["fuse", "split", "host-only"]
    assert [row["device_op_delta"] for row in report["trial_queue"]] == [1, 1, -1]

    attempted = []

    def measure(ids):
        attempted.append(ids)
        return {"cycles": 10}

    selected, _ = compare_choices(
        [component], ["incumbent"], measure, 1, 1, alternatives=alternatives, priority="device_first"
    )
    assert attempted == [["incumbent"], ["fused"]]
    assert selected == ["incumbent"]

    alternatives["fused"]["signature"] = {"parameters": {"batch_products": 2}, "concat_bytes": {"lhs": 200}}
    _, report = compare_choices(
        [component], ["incumbent"], None, 0, 1, alternatives=alternatives, priority="device_first"
    )
    assert [row["option"] for row in report["trial_queue"]] == ["split", "fuse", "host-only"]


@pytest.mark.parametrize("family", ["batch_products", "row_stack", "column_stack", "row_batches"])
def test_eight_products_lower_to_one_dispatch_with_eight_exact_results(family):
    import numpy as np

    from merlin.compiler.frontend import ir
    from merlin.compiler.interface import verify
    from merlin.compiler.interface.materialize import outline, stamp
    from merlin.compiler.pipeline import _run
    from merlin.compiler.placement import place
    from merlin.oot.grading.probe import _dot

    count, m, k, n = 8, 1, 7, 5
    a = f"tensor<{m}x{k}xi8>"
    widths = [n + i if family == "column_stack" else n for i in range(count)]
    b = [f"tensor<{k}x{width}xi8>" for width in widths]
    c = [f"tensor<{m}x{width}xi32>" for width in widths]
    names = ["%lhs"] if family == "column_stack" else [f"%a{i}" for i in range(count)]
    weights = [0] * count if family == "row_stack" else [i // 4 if family == "row_batches" else i for i in range(count)]
    rhs = [f"%b{i}" for i in sorted(set(weights))]
    args = ", ".join([*(f"{v}: {a}" for v in names), *(f"{v}: {b[i]}" for i, v in enumerate(rhs))])
    types = ", ".join(c)
    text = f"module {{ func.func @forward({args}) -> ({types}) {{\n"
    for i in range(count):
        text += _dot(a, b[i], c[i], names[i % len(names)], rhs[weights[i]], str(i))
    text += "func.return " + ", ".join(f"%result{i}" for i in range(count)) + f" : {types}\n}} }}"
    search = place(text, [DESIGN], {"automatic": {"limit": 2}}).search
    (comp,) = search["components"]
    group_sizes = [len(row["sites"]) for row in search["alternatives"]
                   if family in row["signature"].get("parameters", {})]
    expected = ([4, 6, 8] if family == "row_batches" else
                sorted(length for length in range(2, count + 1) for _ in range(count - length + 1)))
    assert sorted(group_sizes) == expected
    # One baseline plus one joint alternative suffices to exercise a long run.
    limited = [cover for cover in comp["options"].values() if len(cover) == 1]
    assert limited and not comp["complete_for_candidates"]
    (row,) = [
        r
        for r in search["alternatives"]
        if len(r["sites"]) == count and family in r["signature"].get("parameters", {})
    ]
    if family == "row_batches":
        assert [row["id"]] in comp["options"].values()
        assert row["signature"]["parameters"]["row_batches"] == [4, 4]
        assert row["signature"]["concat_bytes"] == {"lhs": count * m * k, "rhs": 2 * k * n}
        # A short trial budget must include the repeated-operand strategies,
        # even when subranges of the longest batch would fill the entire queue.
        grouped = place(text, [DESIGN], {"automatic": {"limit": 8, "priority": "device_first"}}).search
        component, = grouped["components"]
        trials = grouped["trial_queue"][:4]
        assert {tuple(trial["fusion_modes"]) for trial in trials} == {
            ("row_batches",), ("row_stack",), ("retain",), ("batch_products",),
        }
        by_id = {r["id"]: r for r in grouped["alternatives"]}
        for trial in trials:
            cover = [by_id[i] for i in component["options"][trial["option"]]]
            assert sorted(s for r in cover for s in r["sites"]) == sorted(component["sites"])
            assert all(trial["fusion_modes"][0] in r["signature"]["parameters"] for r in cover)
        assert grouped["selected"] == grouped["baseline"]
    placement = place(text, [DESIGN], {"automatic": {"selections": {search["program_key"]: [row["id"]]}}})
    module = ir.parse(text)
    outline(ir.entry_function(module), placement.regions, {})
    stamp(module, "forward", placement.units)
    module.verify()
    assert verify(module)["contractions"] == {"gemmini": 1}
    rng = np.random.default_rng(41)
    left = [rng.integers(-128, 128, (m, k), dtype=np.int8) for _ in names]
    right = [rng.integers(-128, 128, (k, widths[i]), dtype=np.int8) for i, _ in enumerate(rhs)]
    outputs, _ = _run(ir.print_generic(module), left + right)
    for i, observed in enumerate(outputs):
        np.testing.assert_array_equal(
            observed, left[i % len(left)].astype(np.int32) @ right[weights[i]].astype(np.int32)
        )


def test_joint_model_proposal_requires_a_real_whole_program_win():
    baseline = ["adevice", "bdevice"]
    components = comparisons(["a", "b"], choices(["a", "b"]), baseline, 64)
    model = ["ahost", "bhost"]

    def measure(ids):
        changed = sum(name.endswith("host") for name in ids)
        return {"cycles": [100, 120, 81][changed]}

    selected, report = compare_choices(components, baseline, measure, 1, 2, model_proposal=model)
    assert report["comparisons"][0]["median_ratio"] == 1.2
    assert selected == model and report["confirmation"]["median_ratio"] == 0.81


def test_resident_tiles_use_paired_trials_and_confirm_the_combination():
    from merlin.compiler.placement.experiment import compare_residency

    options = [{"id": "weights_0", "producer": 0, "consumer": 1},
               {"id": "weights_1", "producer": 1, "consumer": 2}]
    observed = []

    def measure(ids):
        observed.append(ids)
        cycles = 110 if len(ids) == 2 else 70 if ids else 100
        return {"cycles": cycles}

    selected, report = compare_residency(options, measure, 2, 2)

    assert selected == []
    assert observed[:4] == [[], ["weights_0"], ["weights_0"], []]
    assert [row["median_ratio"] for row in report["comparisons"]] == [.7, .7]
    assert report["confirmation"]["median_ratio"] == 1.1


def test_pinned_host_cannot_be_changed_by_automatic_selection():
    (result,) = lower(FIXTURE, [DESIGN], PLAN)
    pinned = {s["site"]: "host" for s in result.placement["sites"]}
    (result,) = lower(
        FIXTURE, [DESIGN], {"schema": "merlin.plan", "placement": {"automatic": {}, "sites": pinned}}
    )
    assert result.dispatch_search["status"] == "only_legal_cover"
    assert all(row["unit"] == "host" for row in result.dispatch_search["alternatives"])


def test_measurement_must_be_bound_to_the_supplied_program(tmp_path):
    runner = tmp_path / "invalid-counter"
    runner.write_text("""#!/usr/bin/env python3
import json
print(json.dumps(dict(schema="merlin.dispatch_measurement.v1", trial_sha256="0"*64,
                      exact=True, context_sha256="a"*64, cycles=42)))
""")
    runner.chmod(0o755)
    with raises(ValueError, contains="mismatched or invalid"):
        lower(FIXTURE, [DESIGN], PLAN, dispatch_runner=DispatchRunner(runner, budget=1, repeats=1))


def test_sibling_motion_preserves_early_host_read_and_requires_dominating_inputs():
    import numpy as np

    from merlin.compiler.frontend import ir
    from merlin.compiler.interface.materialize import outline, stamp
    from merlin.compiler.pipeline import _run
    from merlin.compiler.placement import place
    from merlin.oot.grading.probe import _dot

    a, b, c = "tensor<2x3xi8>", "tensor<3x4xi8>", "tensor<2x4xi32>"
    head = f"module {{ func.func @forward(%lhs: {a}, %u: {b}, %v: {b}) -> ({c}, {c}) {{\n"
    host = f"%seen = tensor.cast %result0 : {c} to {c}\n"
    tail = f"func.return %seen, %result1 : {c}, {c}\n}} }}"
    first = _dot(a, b, c, "%lhs", "%u", "0")
    second = _dot(a, b, c, "%lhs", "%v", "1")
    text = head + first + host + second + tail

    def select(source, budget):
        policy = {"prefer": ["column_stack"], "max_concat_bytes": budget}
        return place(source, [DESIGN], {"automatic": {"fusion": policy}})

    placement = select(text, 24)
    assert len(placement.shared) == 1

    def stack_counts(result):
        stack, = [row for row in fusion_activity(result.search) if row["mode"] == "column_stack"]
        return stack["preferred"], stack["offered"], stack["selected"]

    assert stack_counts(placement) == (True, 1, 1)
    assert placement.regions[0][1]["derivation"]["insert_before_first"]
    module = ir.parse(text)
    outline(ir.entry_function(module), placement.regions, {})
    stamp(module, "forward", placement.units)
    module.verify()
    inputs = [np.arange(size, dtype=np.int8).reshape(shape) - shift
              for size, shape, shift in [(6, (2, 3), 3), (12, (3, 4), 5), (12, (3, 4), 7)]]
    outputs, _ = _run(ir.print_generic(module), inputs)
    for result, rhs in zip(outputs, inputs[1:], strict=True):
        np.testing.assert_array_equal(result, inputs[0].astype(np.int32) @ rhs)
    smaller = select(text, 23)
    assert not smaller.shared
    assert stack_counts(smaller) == (True, 1, 0)
    assert stack_counts(place(text, [DESIGN], {"automatic": {}})) == (False, 1, 0)
    # Same shape and role, but the second operand now arrives after the host use.
    late = f"%later = tensor.cast %v : {b} to {b}\n" + second.replace("%v :", "%later :")
    assert not select(head + first + host + late + tail, 24).shared
    barrier = text.replace("func.func @forward", "func.func private @barrier()\nfunc.func @forward")
    barrier = barrier.replace(host, host + "func.call @barrier() : () -> ()\n")
    assert not select(barrier, 24).shared
