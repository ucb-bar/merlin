"""Reconcile archived graph partitions with the complete ordered physical call stream."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from merlin.verification.application_images import inventory
from merlin.verification.phase_calls import Phase, reconcile
from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from tests.integration.contracts.word_replay import PINS

pytestmark = pytest.mark.skipif(not os.getenv("MERLIN_TEST_WORD_ARCHIVE"), reason="set MERLIN_TEST_WORD_ARCHIVE to the whole-model capture archive (not distributed with the repository)")


def _read(file, expected):
    assert sha256_file(file) == expected
    return json.loads(file.read_bytes())


@pytest.fixture(scope="module")
def archive():
    root = Path(os.environ["MERLIN_TEST_WORD_ARCHIVE"])
    _, report = inventory(root, PINS["index_sha256"])
    return root, report["models"]


def test_prompt_and_fixed_decode(archive, tmp_path):
    root, models = archive
    base = root / "tiny_llama"
    run = _read(base / "execution/run.json", models[base.name]["receipt_sha256"])
    assert sha256_file(base / "model2mlir/bundle.json") == run["source_bundle_sha256"]
    phases = []
    for name in ("prefill", "decode"):
        receipt = run["phases"][name]
        graph = _read(base / "execution/mixed" / name / "program.json", receipt["mixed_program_sha256"])
        assert graph["bundle_sha256"] == run["source_bundle_sha256"]
        assert sha256_file(base / name / "model.pt2") == graph["source_sha256"] == receipt["source_graph_sha256"]
        assert sha256_file(base / name / "model2mlir/model.mlir") == graph["mlir_sha256"] == receipt["model2mlir_sha256"]
        assert len(graph["returns"]) == 1 + 2 * receipt["layers"] == 45
        result = sha256_file(base / "execution" / f"{name}.safetensors")
        golden = sha256_file(base / "reference" / f"{name}.safetensors")
        assert result == golden == receipt["outputs_sha256"] == receipt["reference_sha256"]
        phases.append(Phase(name, graph, receipt, receipt["device_calls"]))
    intervals = reconcile(phases, run["executor"])
    assert len(intervals) == 396 and sum(v.launches for v in intervals) == 35904
    assert intervals[197].stop == intervals[198].start == 1562
    assert phases[1].receipt["inputs"] == [[21363]] and phases[0].receipt["top_id"] == 29963
    write_pretty_json(tmp_path / "intervals.json", [asdict(x) for x in intervals])


def _steps(base, run):
    program = base / "compiled_phases/mixed"
    graphs = {}
    for name, receipt in (("prefix", run["prefix"]), ("denoise", run["steps"][0]), ("action_decode", run["action_decode"])):
        graph = _read(program / name / "program.json", receipt["program_sha256"])
        path = base / "graphs" / name
        assert sha256_file(path / "model.pt2") == graph["source_sha256"]
        if name == "action_decode":
            assert graph["bundle_sha256"] is None and not receipt["device"]
            mlir = path / "model.mlir"
        else:
            assert graph["bundle_sha256"] == run["source_bundle_sha256"]
            mlir = path / "model2mlir/model.mlir"
        assert sha256_file(mlir) == graph["mlir_sha256"] == run["source_phase_mlir_sha256"][name]
        graphs[name] = graph
    assert len(graphs["prefix"]["returns"]) == len(run["live_kv_sha256"]) == 32
    yield Phase("prefix", graphs["prefix"], run["prefix"], run["prefix"]["device"])
    for i, step in enumerate(run["steps"]):
        assert step["step"] == i and step["program_sha256"] == run["steps"][0]["program_sha256"]
        yield Phase(f"denoise-{i}", graphs["denoise"], step, step["device"])
    yield Phase("action_decode", graphs["action_decode"], run["action_decode"], [])


def test_live_action_products(archive, tmp_path):
    root, models = archive
    base = root / "smolvla"
    run = _read(base / "compiled_phases/result.json", models[base.name]["receipt_sha256"])
    index = _read(base / "comparison.json", "d07d1599e419424128f1265191f26574fb9960be9b502808b416df64d6a50b51")
    assert index["compiled_phases"]["result_sha256"] == models[base.name]["receipt_sha256"]
    assert sha256_file(base / "model2mlir/bundle.json") == run["source_bundle_sha256"]
    oracle = _read(base / "reference/result.json", index["reference_hw"]["reference_sha256"])
    steps = _read(base / "reference/steps.json", oracle["steps_sha256"])
    assert len(steps) == 10
    for actual, expected in zip(run["steps"], steps, strict=True):
        assert actual["x_t_sha256"] == expected["input_sha256"]
        assert actual["velocity_sha256"] == expected["velocity_sha256"]
        assert actual["t"] == expected["time"]
    for source in ("reference", "compiled_phases"):
        assert sha256_file(base / source / "actions.safetensors") == oracle["artifact_sha256"]
    dispatch = base / "reference/dispatch.jsonl"
    assert sha256_file(dispatch) == oracle["dispatch_sha256"]
    rows = [json.loads(line) for line in dispatch.read_bytes().splitlines()]
    products = {(r["phase"], r["call"]): r for r in rows}
    assert len(products) == len(rows) == 1723
    phases = list(_steps(base, run))
    intervals = reconcile(phases, run["execution"])
    assert len(intervals) == 1716 and sum(v.launches for v in intervals) == 383410
    skipped = []
    position = 0
    fresh = os.getenv("MERLIN_TEST_ACTION_READBACKS")
    for phase in phases[:-1]:
        stage = "prefix_encode" if phase.name == "prefix" else "flow_denoise"
        for row in sorted(index["phases"][phase.name], key=lambda r: r.get("compiled_physical_start", 6880)):
            source = products.pop((phase.name, row["index"]))
            assert (row["site"], row["role"]) == (source["site"], source["role"])
            assert row["source_region"] == index["stages"][stage]["regions"][row["index"]]["region"]
            if "compiled_node" not in row:
                assert phase.name == "prefix"
                skipped.append(row["source_region"])
                continue
            item = intervals[position]
            position += 1
            assert (item.phase, item.node) == (phase.name, row["compiled_node"])
            assert item.start == row["compiled_physical_start"] and item.stop - item.start == row["physical_count"]
            if fresh:
                _readback(Path(fresh), item, run["execution"]["calls"], source["result_sha256"])
    assert position == len(intervals) and not products
    assert sorted(skipped) == sorted(index["compiled_phases"]["source_prefix_regions_unused_by_kv_boundary"])
    assert intervals[236].start == 920 and intervals[-1].stop == 6880
    write_pretty_json(tmp_path / "intervals.json", [asdict(x) for x in intervals])


def _readback(folder, item, calls, expected):
    """Join each stored BF16 matrix to the logical FP32 reference in batch order."""
    digest = hashlib.sha256()
    for i in range(item.start, item.stop):
        call = calls[i]
        receipt = json.loads((folder / f"{i}.json").read_bytes())
        for key in ("mkn", "programs", "operand_sha256", "output_sha256", "npu_model", "numerics"):
            assert receipt[key] == call[key]
        values = np.load(folder / f"{i}.npy", allow_pickle=False)
        m, _, n = item.mkn
        assert values.dtype == np.dtype("<u2") and values.shape == (m, n)
        assert sha256_bytes(values.tobytes()) == call["output_sha256"]
        digest.update((values.astype("<u4") << 16).tobytes())
    assert digest.hexdigest() == expected
