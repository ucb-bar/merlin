"""Analytical scheduling tests use illustrative rates, never hardware timings."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import arith, builtin, func
from xdsl.dialects.linalg.ops import YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import structured
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import PlacementError, place
from merlin.contracts import load_design
from merlin.verification import reference

DESIGN = load_design(Path(__file__).resolve().parents[4] / "examples/designs/gemmini/spec")


def _second_unit():
    # The same validated arithmetic on two independently scheduled instances.
    return replace(DESIGN, **{field: {**getattr(DESIGN, field), "target": "second"}
                              for field in ("software", "numerics", "isa", "application", "configuration")})


def platform(*devices, parallel=False, cpu=1, rate=64, bandwidth=128, shared=False):
    def unit(macs):
        return dict(macs_per_ns=macs, fp32_macs_per_ns=macs / 2, bytes_per_ns=128, elements_per_ns=16, launch_ns=2)

    return dict(parallel=parallel, units={"host": unit(cpu), **{d.name: unit(rate) for d in devices}},
                links={d.name: dict(resource="bus" if shared else d.name, bytes_per_ns=bandwidth,
                                    latency_ns=2) for d in devices})


def graph(m, *, branches=2, chain=False, shared=True, merge=False):
    lhs = builtin.TensorType(builtin.i8, (m, 16))
    rhs = builtin.TensorType(builtin.i8, (16, 16))
    inputs = [lhs] * branches + [rhs] * (1 if shared else branches)
    block = Block(arg_types=inputs)
    results = [structured.signed_dot(block, block.args[i], block.args[-1 if shared else branches+i])
               for i in range(branches)]
    if merge:
        def add(body):
            a, b, _ = body.args
            total = arith.AddiOp(a, b)
            body.add_ops([total, YieldOp(total.result)])

        results.append(structured._tensor_map(block, results, builtin.i32, add,
                                              input_maps=[AffineMap.identity(2)] * 2))
    if chain:
        # The second contraction consumes the rounded result of the first.
        tail = structured.scaled_readout(block, results[0], 0.5)
        results.append(structured.signed_dot(block, tail, block.args[-1]))
    block.add_op(func.ReturnOp(*results))
    module = builtin.ModuleOp([func.FuncOp("forward", (inputs, [v.type for v in results]), Region(block))])
    return ir.print_generic(module)


def lower(text, model):
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"platform": model}}}
    result = lower_prepared(FrontendProgram.from_prepared_ir("forward", text), [DESIGN], plan, outlined=True)
    source = ir.parse(text)
    rng = np.random.default_rng(42)
    args = [rng.integers(-5, 6, size=v.type.get_shape(), dtype=np.int8)
            for v in ir.entry_function(source).body.block.args]
    for want, got in zip(reference.evaluate(source, args), reference.evaluate(ir.parse(result.text), args), strict=True):
        np.testing.assert_array_equal(got, want)
    return result.dispatch_search


def test_fusion_changes_padding_and_can_lose_to_host():
    model = platform(DESIGN, cpu=4)
    search = lower(graph(8), model)
    chosen, = [row for row in search["alternatives"] if row["id"] in search["selected"]]
    assert chosen["signature"]["parameters"] == {"row_stack": "rhs"}
    assert chosen["work"]["shape_efficiency"] == 1
    assert [r["work"]["shape_efficiency"] for r in search["alternatives"] if r["id"] in search["baseline"]] == [0.5, 0.5]
    best = search["cost_search"]["best"]
    assert "pack" in {e["kind"] for e in best["events"]}
    assert best["estimated_ns"] < search["cost_search"]["baseline"]["estimated_ns"]
    for m, unit in [(1, "host"), (16, DESIGN.name)]:
        result = lower(graph(m, branches=1), model)
        assert [r["unit"] for r in result["alternatives"] if r["id"] in result["selected"]] == [unit]


def test_parallel_split_and_shared_link_are_hypotheses_until_checked():
    devices = [DESIGN, _second_unit()]
    source = graph(16, shared=False)

    def plan(shared):
        search = place(source, devices, {"automatic": {"platform": platform(*devices, parallel=True,
                                                                          bandwidth=32, shared=shared)}}).search
        assert search["baseline"] == search["selected"]
        return search["cost_search"]

    split = plan(False)
    assert split["complete"] and split["best"]["estimated_ns"] < split["baseline"]["estimated_ns"]
    assert {e["resource"] for e in split["best"]["events"] if e["kind"] == "compute"} == {d.name for d in devices}
    shared = plan(True)["best"]
    assert shared["estimated_ns"] > split["best"]["estimated_ns"]
    bus = sorted((e["start_ns"], e["end_ns"]) for e in shared["events"] if e["resource"] == "link:bus")
    assert all(end <= start for (_, end), (start, _) in zip(bus, bus[1:]))


def test_host_can_shorten_the_critical_path_even_if_it_loses_each_dot():
    model = platform(DESIGN, parallel=True, cpu=40)
    single = lower(graph(16, branches=1), model)["cost_search"]["best"]
    assert [e["resource"] for e in single["events"] if e["kind"] == "compute"] == [DESIGN.name]
    search = lower(graph(16, shared=False, merge=True), model)["cost_search"]
    best = search["best"]
    assert best["estimated_ns"] < search["baseline"]["estimated_ns"]
    merge = best["events"][-1]
    parents = [best["events"][i] for i in merge["depends_on"]]
    assert merge["resource"] == "host"
    assert {p["kind"] for p in parents} == {"compute", "output"}
    assert merge["start_ns"] == max(p["end_ns"] for p in parents)


def test_returned_intermediate_and_host_rounding_hold_up_a_consumer():
    search = lower(graph(16, branches=1, chain=True), platform(DESIGN, parallel=True))
    timeline = search["cost_search"]["baseline"]
    compute = [e for e in timeline["events"] if e["kind"] == "compute"]
    assert [e["resource"] for e in compute] == [DESIGN.name, "host", DESIGN.name]
    assert all(a["end_ns"] <= b["start_ns"] for a, b in zip(compute, compute[1:]))
    assert len(timeline["critical_path"]) == len(timeline["events"])


def test_incomplete_rates_and_budget_do_not_claim_optimality():
    source = graph(16)
    model = platform(DESIGN)
    limited = place(source, [DESIGN], {"automatic": {"platform": dict(model, max_plans=1)}}).search
    assert not limited["cost_search"]["complete"] and limited["baseline"] == limited["selected"]
    missing = place(source, [DESIGN], {"automatic": {"platform": platform()}}).search
    assert missing["cost_search"]["unpriced"] and missing["baseline"] == missing["selected"]
    model["units"]["host"]["macs_per_ns"] = float("nan")
    with pytest.raises(PlacementError, match="rate"):
        place(source, [DESIGN], {"automatic": {"platform": model}})


def test_small_budget_can_compose_two_improvements():
    model = dict(platform(DESIGN, cpu=40), max_plans=3)
    result = lower(graph(1, branches=1, chain=True), model)
    assert not result["cost_search"]["complete"]
    assert [r["unit"] for r in result["alternatives"] if r["id"] in result["selected"]] == ["host", "host"]


def test_mixed_frontend_graph_is_exact_and_costed():
    from merlin.compiler.pipeline import lower as lower_bundle

    capture = Path(__file__).resolve().parents[3] / "fixtures/frontend/int8"
    policy = {"automatic": {"platform": platform(DESIGN, cpu=4)}}
    program, = lower_bundle(capture, [DESIGN], {"schema": "merlin.plan", "placement": policy})
    assert program.record["check"]["final"]["ok"]
    search = program.dispatch_search
    assert search["cost_search"]["complete"]
    assert {r["unit"] for r in search["alternatives"] if r["id"] in search["selected"]} == {"host", DESIGN.name}


def test_window_and_sum_charge_external_tensors_and_lane_work():
    from merlin.compiler.interface.elementwise import pool_witness, sum_witness
    from merlin.compiler.semantic.convolution import Window2D

    window = Window2D((2, 9, 8, 5), (3, 3), (2, 2), (1, 1), (1, 1, 0, 2))
    model = platform(DESIGN)
    for witness, reads, taps in [
        (pool_witness(DESIGN, "byte_pool", window), 2 * 9 * 8 * 5, 9),
        (sum_witness(DESIGN, "byte_sum", (2, 16, 16), 0), 2 * 2 * 16 * 16, 1),
    ]:
        # Feed the original computation back through discovery, without placement metadata.
        region = next(op for op in ir.parse(witness).ops if op.sym_name.data == "region")
        source = func.FuncOp("forward", region.function_type, region.body.clone())
        result = lower(ir.print_generic(builtin.ModuleOp([source])), model)["cost_search"]
        assert result["complete"] and result["evaluated"] == 2
        _, ingress, compute, egress = result["baseline"]["events"]
        assert ingress["bytes"] == reads
        assert compute["compute_ns"] == taps * egress["bytes"] / model["units"][DESIGN.name]["elements_per_ns"]
