"""Replay the Atlas connected graph experiment from its actual timed images.

Set MERLIN_ATLAS_CONNECTED to the directory containing results.json and the
width-{64,288}-{mandatory,optimized} directories. Use MERLIN_ATLAS_FACTS
with the Atlas register-array facts and select the native ATLAS_EMIT tool.
"""

import json
import os
from pathlib import Path

import pytest

from merlin.tools.cca import analysis, api
from merlin.tools.cca import word_image as atlas
from merlin.tools.cca.registers import compare_schedules


def test_branch_reads_the_callers_register(tmp_path):
    facts = os.getenv("MERLIN_ATLAS_FACTS")
    if not facts:
        pytest.skip("set MERLIN_ATLAS_FACTS to the scalar decoder facts")
    spec = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"
    # BEQ x1, x0, +3 words. NOP in the delay slot, EBREAK or ECALL.
    words = tmp_path / "branch.hex"
    words.write_text("00008363\n00000013\n00100073\n00000073\n")
    for value, stop in ((None, "branch on an unknown value"), (0, "ecall"), (1, "ebreak")):
        result = api.lift(target=spec, facts=Path(facts), words=words, out=tmp_path / str(value),
                          registers={} if value is None else {"x1": value}, html=False)
        assert result["status"]["reason"].startswith(stop)


@pytest.mark.parametrize("width", [64, 288])
def test_atlas_native_graph_pair(tmp_path, width):
    keys = ("MERLIN_ATLAS_CONNECTED", "MERLIN_ATLAS_FACTS", "ATLAS_EMIT")
    if not all(os.environ.get(k) for k in keys):
        pytest.skip("set " + ", ".join(keys))
    root, facts, emit = (Path(os.environ[k]) for k in keys)
    target = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"
    saved = json.loads((root / "results.json").read_text())
    lifts = []
    for pipeline in ("mandatory", "optimized"):
        compiled = root / f"width-{width}-{pipeline}" / "compiled"
        kwargs = {"target": target, "facts": facts, "image": compiled / "program.bin",
                      "compile_dir": compiled, "image_emitter": emit, "html": False}
        lift = api.lift(**kwargs, image_run=compiled.parent/"run-0", out=tmp_path / pipeline)
        from merlin.tools.cca.timeline import _connected_memory, image_timing
        run = lift["compiler"]["timeline"]
        assert run["checked_bytes"] == (18432 if width == 64 else 57344)
        if width == 64 and pipeline == "mandatory":
            inputs, dram = [(compiled.parent / "run-0" / name).read_bytes() for name in ("input.bin", "dram.bin")]
            for memory, where in ((inputs, 0), (dram, -4097), (dram, -1)):
                corrupt = bytearray(memory)
                corrupt[where] ^= 1
                with pytest.raises(ValueError, match="guards"):
                    _connected_memory(lift, run["case"], corrupt if memory is inputs else inputs,
                                      corrupt if memory is dram else dram)
        assert image_timing(lift,compiled.parent/"run-1")["command_count"] == run["command_count"]
        assert run["product_examples"][0]["issue"] == (1656 if pipeline=="mandatory" else 1616)
        if width == 64:
            assert run["dma_channel_intersections"].get("compute",0)==(0 if pipeline=="mandatory" else 10)
        if lifts:
            with pytest.raises(ValueError,match="program identity"):
                image_timing(lifts[0],compiled.parent/"run-0")
        compiler = lift["compiler"]
        assert compiler["declared_pipeline"] == pipeline and compiler["timing"]["static_delay_slots"] == 29
        assert compiler["timing"]["static_control"]["conditional_direct"] == 3
        assert len(compiler["events"]) == lift["status"]["commands"]
        assert all(compiler["words"][event["pc"]]["instruction"] == event["name"] for event in lift["events"])
        samples = [row for row in saved["cases"] if row["width"] == width and row["pipeline"] == pipeline]
        assert len(samples) == 2 and all(row["numerically_exact"] and not any(row["mismatching_bytes"].values())
                                         and row["image_sha256"] == compiler["binary_sha256"] for row in samples)
        lifts.append(lift)
    report = analysis.compare(*lifts)
    assert report["contract_comparison"] == "matching_checked_schedules"
    left, right = report["candidate"], report["expert"]
    for side in (left, right):
        assert not side["barriers"]
        assert side["register_dependencies"]["resolved_reads"]["mxu0_weights"] == width // 16
        assert "unresolved_register_reads" not in side["register_dependencies"]["limitations"]
        assert not side["effect_profile"]["host_footprints"]["read"]["unattributed_bytes"]
    delta = report["dma_schedule"]
    right["compiler"]["timeline"]["dram_sha256"] = "0" * 64
    assert not compare_schedules(left, right)["paired_timing"]["matched"]
    assert delta["paired_timing"]["expert_minus_candidate_cycles"] == (-199 if width==64 else -548)
    assert delta in report["compiler_hints"]
    assert delta["relation"] == "reordered_dma_requests"
    assert delta["same_logical_dma_multiset"] and delta["candidate_delay_cycles"] > delta["expert_delay_cycles"]
    assert [(r["tensor"], r["wait"]) for r in delta["candidate_prefix"]] == [("a", 7), ("w", 3)]
    assert [(r["tensor"], r["wait"]) for r in delta["expert_prefix"]] == [("w", 3), ("a", 7)]
    assert compare_schedules(left, left) is None
    assert left["effect_profile"]["host_footprints"]["read"]["modeled_requests"] == width * 5 // 32
    assert right["effect_profile"]["host_footprints"]["read"]["modeled_requests"] == width * 5 // 32
    with pytest.raises(ValueError, match="complete unassumed"):
        api.lift(**kwargs, out=tmp_path / "partial", max_events=1)
    with pytest.raises(ValueError, match="manifest differs"):
        api.lift(**(kwargs | {"image": Path(lifts[0]["program"]["path"])}), out=tmp_path / "swapped")
    machine = (compiled / "atlas-machine.mlir").read_bytes()
    changed = machine.replace(b"cycles = 31 : i32", b"cycles = 1 : i32", 1)
    with pytest.raises(ValueError, match="insufficient issue spacing"):
        atlas._emit(emit, "--map-json", changed)


def test_atlas_oot_image_and_abi_match_the_native_tile(tmp_path):
    """Exercise the physical adapter independently of the OOT frontend conversion."""
    import subprocess

    from merlin.compiler.interface.tiles import tile_program
    from merlin.contracts import load_design
    from merlin.runtime.device_image import publish_image

    keys = ("MERLIN_ATLAS_FACTS", "ATLAS_EMIT", "ATLAS_OPT")
    if not all(os.environ.get(k) for k in keys):
        pytest.skip("set " + ", ".join(keys))
    facts, emit, opt = (Path(os.environ[k]) for k in keys)
    root = Path(__file__).resolve().parents[4] / "examples/designs/atlas"
    spec = root / "spec"
    source = tile_program(load_design(spec), "mxu1_matmul", seeded=True).encode()
    native = b"""module {
  func.func @forward(%a: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>,
                     %s: tensor<32x32xbf16>) -> tensor<32x32xbf16> {
    %result = "atlas_tile.mxu1_matmul"(%a, %w, %s)
      : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>, tensor<32x32xbf16>) -> tensor<32x32xbf16>
    return %result : tensor<32x32xbf16>
  }
}"""
    abi = tmp_path / "abi.json"
    machine = subprocess.check_output([opt, f"--lower-atlas-tile-to-virtual=abi-report={abi}",
                                       "--atlas-compile", "-"], input=native)
    code = subprocess.check_output([emit, "--raw-le32", "-"], input=machine)
    (tmp_path / "input.mlir").write_bytes(source)
    (tmp_path / "machine.mlir").write_bytes(machine)
    record = publish_image(tmp_path, source, {"designs": {"atlas": str(spec)}}, "atlas",
                           code=code, abi=json.loads(abi.read_bytes()),
                           metadata={"format": "raw-le32", "mapping": "mxu1_matmul", "word_count": len(code) // 4})
    record.update(schema="merlin.oot.compile", stages=[{"level": "isa", "ir": "machine.mlir"}],
                  passes=["lower-atlas-tile-to-virtual", "atlas-compile"])
    (tmp_path / "compile.json").write_text(json.dumps(record))
    options = {"target": root / "spec", "facts": facts, "image": tmp_path / "program.bin",
                   "compile_dir": tmp_path, "image_emitter": emit, "html": False}
    lift = api.lift(**options, out=tmp_path / "run")
    assert lift["compiler"]["dispatch"] == {"function": "forward", "mapping": "mxu1_matmul"}
    assert {name for row in lift["compiler"]["events"] for name in row["tensors"]} == {
        "inputs[0]", "inputs[1]", "inputs[2]", "outputs[0]",
    }
    assert "contract" not in lift["compiler"]
    abi.write_text("{}")
    with pytest.raises(ValueError, match="ABI differs"):
        api.lift(**options, out=tmp_path / "stale")
