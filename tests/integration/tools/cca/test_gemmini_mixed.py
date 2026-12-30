"""Compile and lift mixed Gemmini devices with the sibling compiler on PYTHONPATH.

PYTHONPATH=src:../gemmini-mlir MERLIN_GEMMINI_FACTS=out/tools/circt/gemmini \
    pytest -q tests/integration/tools/cca/test_gemmini_mixed.py
"""

import json
import os
from pathlib import Path

import pytest

from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.oot.grading.families import conv_program
from merlin.oot.repository import forms, hooks, scaffold
from merlin.tools.cca import analysis, api, compiler
from merlin.tools.cca import mixed as gemmini
from merlin.tools.cca.lifting import load_target

SPEC = Path(__file__).resolve().parents[4] / "examples/designs/gemmini/spec"


@pytest.fixture
def mixed():
    if not (facts := os.getenv("MERLIN_GEMMINI_FACTS")):
        pytest.skip("set MERLIN_GEMMINI_FACTS")
    backend = pytest.importorskip("conversion.input_to_matrix.mixed")
    return backend.compile_mixed, {"target": SPEC, "facts": Path(facts), "html": False}


def _window(mixed, tmp_path, route):
    tmp_path.mkdir()
    compile_mixed, args = mixed
    source, build = tmp_path / "placed.mlir", tmp_path / "native"
    program = conv_program({"c": 16, "f": 19, "kernel": 3, "stride": 2, "h": 7, "w": 9})
    prepared = FrontendProgram.from_prepared_ir("forward", program)
    policy = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["direct_convolution"]}}}}
    source.write_text(lower_prepared(prepared, [load_design(SPEC)], policy, outlined=True).text)
    record = compile_mixed(source, SPEC, build, convolution=route)
    dispatch, = record["dispatches"]
    assert dispatch["path"] == route
    lift = api.lift(**args, elf=build / "dispatches.o", out=tmp_path / "lift", entry=dispatch["symbol"],
                    compile_dir=build, compile_input=source,
                    buffers={"a0": ("image", 7 * 9 * 16, None), "a1": ("weights", 3 * 3 * 16 * 19, None),
                             "a2": ("output", 4 * 5 * 19 * 4, None)})
    bound = lift["compiler"]
    assert bound["contract"]["window"]["stride"] == [2, 2]
    assert bound["rolling_proof"]["retained_rows_per_advance"] == 1
    assert "replay" not in bound
    assert sum(bound["commands"].values()) == len(lift["events"])
    compute = next(e for e in lift["events"] if e["form"] == "compute")
    reads = compute["effects"]["local_reads"]
    assert [r["rows"][0] for r in reads] == [compute["fields"]["a_row"] + 2 * i for i in range(5)]
    candidate = api.analyze(tmp_path / "lift", tmp_path / "study")["candidate"]
    assert candidate["effect_profile"]["host_footprints"]["read"]["unresolved_requests"] == 0
    image = next(e for e in lift["events"] if e["name"] == "LOAD_CMD" and e["fields"]["host_address"])
    image["operands"]["rs1"]["value"] += 1
    image["fields"]["host_address"] += 1
    with pytest.raises(ValueError, match="move_in.host_address"):
        compiler.bind(lift, load_target(args["target"], args["facts"]), build, compile_input=source, max_events=5000)
    return candidate


def test_rolling_projection_checks_the_assembled_image_address_and_fence_tradeoff(mixed, tmp_path):
    pytest.importorskip("z3")
    left, right = (_window(mixed, tmp_path / route, route) for route in ("rolling", "rolling_grouped"))
    compared = analysis.compare_observations(left, right)
    delta = compared["rolling_delta"]
    assert any(h["relation"] == "checked_grouping" and h["evidence"] == delta for h in compared["compiler_hints"])
    assert delta["same_non_fence_counts"] and delta["fences_removed"] > 0
    assert delta["extra_cache_bytes"] > 0
    assert delta["candidate"]["image_load_count"] < delta["expert"]["image_load_count"]
    assert delta["library_route"]["id"] == "spatial.grouped_rolling_window"
    assert gemmini.rolling_delta(left, {**right, "target": {}}) is None


def test_mixed_product_binds_the_checked_pass_and_rv64_object(mixed, tmp_path):
    compile_mixed, args = mixed
    from conversion.input_to_matrix.command_pipeline import load_pipeline

    source, repo, build = tmp_path / "placed.mlir", tmp_path / "compiler", tmp_path / "native"
    source.write_text(forms.placed_program("dispatch", 17, 64, 64, design=load_design(SPEC)))
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["commands", "isa"],
                    design=SPEC, input="merlin.placed")
    pipeline = {"schema": hooks.PIPELINE_SCHEMA, "passes": [
        {"name": "widen", "after": "commands", "library": "dense.widen_loads"},
    ]}
    (repo / "dialect/transforms/pipeline.json").write_text(json.dumps(pipeline))
    record = compile_mixed(source, SPEC, build, command_passes=load_pipeline(repo))
    dispatch, = record["dispatches"]
    kwargs = dict(**args, elf=build / "all-dispatches.o", entry=dispatch["symbol"], compile_dir=build,
                  compile_input=source, buffers={"a0": ("lhs", 17 * 64, None), "a1": ("rhs", 64 * 64, None),
                                                 "a2": ("output", 17 * 64 * 4, None)})
    lift = api.lift(out=tmp_path / "lift", **kwargs)
    from merlin.tools.cca.inverse import products

    path = {"complete":True,"basis":"scalar_interpretation"}
    contract = lift["compiler"]["contract"]
    actual = products(lift,contract,path)
    assert actual["status"]=="complete_tile_coordinates"
    assert actual["order"]["instances"]==32
    control=next(e for e in lift["events"] if e["name"]=="PRELOAD_CMD")
    control["fields"]["destination_accumulate"]=1
    assert products(lift,contract,path)["reason"]=="accumulator discontinuity"
    assert products(lift,contract,path | {"complete":False})["status"]=="unresolved"
    step, = lift["compiler"]["passes"]
    assert step["declared_library"] == "dense.widen_loads"
    assert step["changed_selected_commands"]
    assert len(lift["compiler"]["events"]) == lift["status"]["commands"]
    receipt = build / record["command_pipeline"]
    document = json.loads(receipt.read_text())
    document["passes"][0]["before_sha256"] = "0" * 64
    receipt.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="unbound command rewrite"):
        api.lift(out=tmp_path / "mutant", **kwargs)


def test_replay_selected_calls_from_retained_harnesses(mixed, tmp_path):
    """Run with MERLIN_GEMMINI_REPLAYS pointing at the optimization-tools experiment root."""
    if not (directory := os.getenv("MERLIN_GEMMINI_REPLAYS")):
        pytest.skip("set MERLIN_GEMMINI_REPLAYS to the output directory of tests/integration/designs/gemmini/replay_mixed.py (also needs the RISC-V toolchain and spike-timing)")
    _, args = mixed
    base = Path(directory)
    symbol = "merlin_gemmini_dispatch_0"
    run = base / "rolling-command-replay/stride2-narrow/forward/rolling_grouped"
    conv = api.lift(**args, elf=run / "forward.elf", entry=symbol, out=tmp_path / "conv", compile_dir=run,
                    compile_input=run.parent / "interface.mlir", compile_timing=run / "run/spike-timing/spike-timing.json",
                    buffers={"a0": ("image", 7854, None), "a1": ("weights", 2907, None),
                             "a2": ("bias", 76, None), "a3": ("output", 2584, None)})
    from merlin.tools.cca.graph import attach_replay, graph_coverage

    graph=graph_coverage(run.parent/"interface.mlir",run,design="gemmini")
    attach_replay(graph,tmp_path/"conv")
    assert graph["selected_replay"]["commands"]==1440
    match, = conv["compiler"]["replay"]["matched_calls"]
    assert match["commands"] == len(conv["events"]) == 1440
    matrix = base / "oot-commands-integration/nested-mixed-command-replay"
    options = dict(**args, elf=matrix / "trips-7/forward.elf", entry=symbol, compile_dir=matrix / "compile",
                   compile_input=matrix / "placed.mlir",
                   compile_timing=matrix / "trips-7/replay/spike-timing/spike-timing.json",
                   buffers={"a0": ("lhs", 256, None), "a1": ("rhs", 256, None), "a2": ("output", 1024, None)})
    lift = api.lift(**options, out=tmp_path / "matrix", compile_inputs=matrix / "trips-7/inputs.npz")
    matrix_graph=graph_coverage(matrix/"placed.mlir",matrix/"compile",design="gemmini")
    with pytest.raises(ValueError,match="does not belong"):
        attach_replay(matrix_graph,tmp_path/"conv")
    attach_replay(matrix_graph,tmp_path/"matrix")
    assert matrix_graph["selected_replay"]["invocations"]==4
    assert [row["commands"] for row in lift["compiler"]["replay"]["matched_calls"]] == [10] * 4
    with pytest.raises(ValueError, match="does not execute"):
        api.lift(**options, out=tmp_path / "wrong-inputs", compile_inputs=matrix / "trips-0/inputs.npz")
    measured = json.loads(options["compile_timing"].read_text())
    measured["estimated_cycles"] += 1
    options["compile_timing"] = tmp_path / "wrong-timing.json"
    options["compile_timing"].write_text(json.dumps(measured))
    with pytest.raises(ValueError, match="matching cycle estimates"):
        api.lift(**options, out=tmp_path / "wrong-timing", compile_inputs=matrix / "trips-7/inputs.npz")
