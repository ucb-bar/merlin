"""Reachable-only external parameters: pruned inputs, compacted payload, exact bytes."""

import json
import struct
from dataclasses import replace
from hashlib import sha256

import pytest

from merlin.compile.c_parameters import PAYLOAD_ALIGNMENT, bind_application_parameters
from merlin.frontends.compile_inputs import load_compile_inputs, stage_compile_inputs
from merlin.semantic_compiler.input_pruning import prune_unused_inputs, verify_unused_input_pruning
from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType
from merlin.semantic_compiler.source_preparation import prepare_source, verify_source_preparation
from merlin.tests.ir.test_compile_inputs import _write_weighted_capture


def _two_weight_stage(tmp_path):
    capture, stage = tmp_path / "capture", tmp_path / "stage"
    _write_weighted_capture(capture, shared_weight=True)
    header = json.dumps(
        {
            "a.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
            "b.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [16, 32]},
        }
    ).encode()
    a, b = struct.pack("<4f", 1, 2, 3, 4), struct.pack("<4I", 0x80000000, 1, 0x7FC12345, 0x7F7FFFFF)
    members = {
        "weights.safetensors": struct.pack("<Q", len(header)) + header + a + b,
        "weights.safetensors.manifest.json": json.dumps(
            {
                "0": {"kind": "param", "weight": "a.weight", "dtype": "float32", "shape": [2, 2]},
                "1": {"kind": "param", "weight": "b.weight", "dtype": "float32", "shape": [2, 2]},
                "2": {"kind": "input", "name": "input"},
            }
        ).encode(),
    }
    receipt = json.loads((capture / "capture_receipt.json").read_text())
    for name, raw in members.items():
        (capture / name).write_bytes(raw)
        receipt["artifacts"][name] = {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}
    (capture / "capture_receipt.json").write_text(json.dumps(receipt))
    stage_compile_inputs(capture, stage)
    return stage, load_compile_inputs(stage), b


def _source():
    type_ = TensorType((2, 2), "f32", "raw-bit-pattern")
    inputs = tuple(SemanticNode(f"arg{i}", "input", (), type_, effect="input") for i in range(3))
    # arg0 is read only by a dead computation; arg1 is the only live parameter.
    dead = SemanticNode("dead", "concat", ("arg0", "arg2"), replace(type_, shape=(4, 2)), (("axis", 0),))
    live = SemanticNode("out", "concat", ("arg1", "arg2"), replace(type_, shape=(4, 2)), (("axis", 0),))
    return KernelRequest(
        (*inputs, dead, live),
        ("out",),
        ("external",),
        tuple((node.id, "external") for node in inputs),
        "synthetic",
        lowering_policy="diagnostic",
    )


def test_pruning_removes_only_unread_candidates_and_replays():
    source = _source()
    pruned, receipt = prune_unused_inputs(source, ("arg0", "arg1"))
    assert pruned.digest() == source.digest()  # arg0 still has a (dead) reader
    prepared, record = prepare_source(source, removable_inputs=("arg0", "arg1"))
    assert [node.id for node in prepared.nodes] == ["arg1", "arg2", "out"]
    assert prepared.input_storages == (("arg1", "external"), ("arg2", "external"))
    assert record["schema"] == "merlin.source_preparation.v5"
    assert verify_source_preparation(prepared, record).digest() == source.digest()
    runtime, _ = prepare_source(source, removable_inputs=("arg1",))
    assert {node.id for node in runtime.nodes if node.effect == "input"} == {"arg0", "arg1", "arg2"}
    unpruned, plain = prepare_source(source)
    assert "arg0" in {node.id for node in unpruned.nodes}
    assert plain["schema"] != "merlin.source_preparation.v5"


def test_pruning_receipt_tampering_is_rejected():
    source = _source()
    source = replace(source, nodes=tuple(node for node in source.nodes if node.id != "dead"))
    pruned, receipt = prune_unused_inputs(source, ("arg0",))
    assert verify_unused_input_pruning(pruned, receipt).digest() == source.digest()
    for changed in (dict(receipt, candidates=[]), dict(receipt, removed=[])):
        with pytest.raises(ValueError):
            verify_unused_input_pruning(pruned, changed)


def test_reachable_parameters_bind_a_compacted_exact_payload(tmp_path):
    stage, staged, live_bytes = _two_weight_stage(tmp_path)
    source, _ = prepare_source(_source(), removable_inputs=("arg0", "arg1"))
    full = bind_application_parameters(stage, staged, _source())
    assert full.node_ids == ("arg0", "arg1") and full.payload_bytes == 32
    reachable = bind_application_parameters(stage, staged, source, reachable_only=True)
    assert reachable.node_ids == ("arg1",) and reachable.pruned_arg_indices == (0,)
    assert reachable.entries[0].offset == 0 and reachable.payload_bytes == 16
    assert reachable.source_ranges == ((16, 16, 0),)
    assert reachable.payload_sha256 == sha256(live_bytes).hexdigest()
    record = reachable.record()
    assert record["selection"]["source_payload_sha256"] == full.payload_sha256
    assert record["selection"]["alignment"] == PAYLOAD_ALIGNMENT
    reachable.write_payload(tmp_path / "parameters.bin")
    assert (tmp_path / "parameters.bin").read_bytes() == live_bytes
    assert "selection" not in full.record()
    with reachable.archive_path.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"\x01")
    with pytest.raises(ValueError):
        reachable.write_payload(tmp_path / "bad.bin")
    assert not (tmp_path / "bad.bin").exists()


def test_pruning_many_interleaved_inputs_round_trips():
    type_ = TensorType((2,), "f32", "raw-bit-pattern")
    inputs = tuple(SemanticNode(f"arg{i}", "input", (), type_, effect="input") for i in range(9))
    out = SemanticNode("out", "concat", ("arg1", "arg4", "arg8"), replace(type_, shape=(6,)), (("axis", 0),))
    source = KernelRequest(
        (*inputs, out),
        ("out",),
        ("external",),
        tuple((node.id, "external") for node in inputs),
        "synthetic",
        lowering_policy="diagnostic",
    )
    pruned, receipt = prune_unused_inputs(source, [f"arg{i}" for i in range(9)])
    assert [key for key, _ in pruned.input_storages] == ["arg1", "arg4", "arg8"]
    assert verify_unused_input_pruning(pruned, receipt).digest() == source.digest()
