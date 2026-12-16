"""Optimization evidence must follow declared memory effects and complete path scope."""

import json

import pytest

from merlin.infra.artifacts import file_sha256
from merlin.tools.cca import api
from merlin.tools.cca.analysis import analyze, compare


def _event(seq, *, read=False, load=False, address=128, row=16, config=0):
    region = {"field": "tile", "memory": "banked", "rows": [row, row + 4], "columns": 4, "storage_fact": "rtl"}
    event = {"seq": seq, "pc": 4 * seq, "name": "DECODED", "operands": {}, "effects": {
        "local_reads": [region] if read else [], "local_writes": [region] if load else [],
        "host_writes": {"ranges": []},
    }}
    if load:
        event["effects"]["copy"] = {"host_ranges": [[address, address + 16]], "configuration": {"scale": config}}
    return event


def _lift(events, *, address=128, spec="same"):
    return {
        "events": events,
        "sites": [{"pc": e["pc"], "source": "example.S:1", "loops": [0]} for e in events],
        "program": {"kind": "elf", "sha256": "example", "buffers": {"weight": {"address": address, "bytes": 16}}},
        "status": {"reason": "returned from the entry", "commands": len(events)},
        "target": {"spec": {"sha256": spec}, "effect_identity": {"binding_sha256": "binding", "facts_sha256": "facts"}},
    }


def _candidate():
    return _lift([_event(0, load=True), _event(1, read=True), _event(2),
                  _event(3, load=True), _event(4, read=True)])


def test_identifies_expert_reuse_with_different_host_and_local_addresses():
    expert = _lift([_event(0, load=True, address=1024, row=40), _event(1, read=True, row=40),
                    _event(2, read=True, row=40)], address=1024)
    result = compare(_candidate(), expert)
    assert result["opportunities"][0]["candidate_loads"] == [0, 3]
    assert result["opportunities"][0]["expert_loads"] == [0]
    assert result["opportunities"][0]["logical_ranges"] == (("weight", 0, 16),)
    assert result["candidate"]["observations"][0]["evidence"][0]["source"] == "example.S:1"
    assert compare(_candidate(), {**expert, "target": {"spec": {"sha256": "other"}}})["opportunities"] == []
    expert["status"]["truncated"] = True
    assert compare(_candidate(), expert)["opportunities"][0]["status"] == "partial_observation"


@pytest.mark.parametrize("intervening", ["host_write", "relative_host_write", "scalar_store", "unknown_effect",
                                         "local_overwrite", "scale_change"])
def test_refuses_redundancy_when_value_or_storage_history_changes(intervening):
    candidate = _candidate()
    events = candidate["events"]
    hit = events[2]
    if intervening == "host_write":
        hit["effects"]["host_writes"] = {"ranges": [[140, 148]]}
    elif intervening == "relative_host_write":
        hit["effects"]["host_writes"] = {"ranges": [[-32, -16]], "relative_to": "the initial stack pointer"}
    elif intervening == "scalar_store":
        hit["host_writes_since_previous"] = [{"pc": 6, "range": [129, 131]}]
    elif intervening == "unknown_effect":
        hit["effects"] = {"unknown": "opaque command"}
    elif intervening == "local_overwrite":
        hit["effects"]["local_writes"] = [{"memory": "banked", "rows": [19, 21]}]
    else:
        events[3]["effects"]["copy"]["configuration"]["scale"] = 42
    assert analyze(candidate)["observations"] == []


def test_proposal_requires_named_buffer_identity():
    expert = _lift([_event(0, load=True), _event(1, read=True), _event(2, read=True)])
    del expert["program"]["buffers"]
    result = compare(_candidate(), expert)
    assert result["expert"]["observations"]
    assert not result["opportunities"]
    hint, = result["compiler_hints"]
    assert hint["family"] == "resident_operand" and hint["expert_loads"] == [0]
    assert hint["candidate_kind"] == "repeated_copy"
    expert["target"]["effect_identity"]["facts_sha256"] = "different"
    assert compare(_candidate(), expert)["compiler_hints"] == []


def test_reads_precomputed_analysis_as_expert(tmp_path):
    expert = _lift([_event(0, load=True), _event(1, read=True), _event(2, read=True)])
    candidate_dir, expert_dir = tmp_path / "candidate", tmp_path / "expert"
    candidate_dir.mkdir()
    expert_dir.mkdir()
    (candidate_dir / "lifted.json").write_text(json.dumps(_candidate()))
    (expert_dir / "lifted.json").write_text(json.dumps(expert))
    api.analyze(expert_dir, expert_dir)
    raw = api.analyze(candidate_dir, tmp_path / "raw", expert=expert_dir)
    prepared = api.analyze(candidate_dir, tmp_path / "cached", expert=expert_dir / "analysis.json")
    assert prepared["opportunities"] == raw["opportunities"]
    assert len(prepared["opportunities"]) == 1


def test_catalog_resolves_only_the_bound_digest_and_refuses_escape(tmp_path):
    expert = _lift([_event(0, load=True), _event(1, read=True), _event(2, read=True)])
    candidate_dir, expert_dir = tmp_path / "candidate", tmp_path / "expert"
    candidate_dir.mkdir()
    expert_dir.mkdir()
    (candidate_dir / "lifted.json").write_text(json.dumps(_candidate()))
    (expert_dir / "lifted.json").write_text(json.dumps(expert))
    api.analyze(expert_dir, expert_dir)
    prepared = expert_dir / "analysis.json"
    catalog = tmp_path / "experts.json"
    row = {"analysis": "expert/analysis.json", "analysis_sha256": file_sha256(prepared),
           "program_sha256": "example", "scope": "sample"}
    doc = {"schema": "merlin.cca_expert_catalog", "experts": {"known": row}}
    catalog.write_text(json.dumps(doc))
    result = api.analyze(candidate_dir, tmp_path / "checked", expert_catalog=catalog, expert_id="known")
    assert result["selected_expert"] == {"id": "known", **row}
    assert result["opportunities"]
    with pytest.raises(ValueError, match="unknown or malformed CCA expert"):
        api.analyze(candidate_dir, tmp_path / "unknown", expert_catalog=catalog, expert_id="../known")
    row["analysis"] = "expert/../expert/analysis.json"
    catalog.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="relative to its catalog"):
        api.analyze(candidate_dir, tmp_path / "outside", expert_catalog=catalog, expert_id="known")
    row["analysis"] = "expert/analysis.json"
    row["analysis_sha256"] = "bad"
    catalog.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="digest differs"):
        api.analyze(candidate_dir, tmp_path / "bad", expert_catalog=catalog, expert_id="known")


def _strided_load(seq, address, row, *, blocks=1, stride=16):
    result = _event(seq, load=True, address=address, row=row)
    effects = result["effects"]
    region = effects["local_writes"][0]
    effects["local_writes"] = [region | {"rows": [row + 8 * i, row + 8 * i + 4]} for i in range(blocks)]
    effects["copy"]["host_ranges"] = [[address + stride * i, address + stride * i + 4 * blocks] for i in range(4)]
    result["reads"] = {"regions": [{"address": address, "rows": 4, "row_stride": stride, "row_bytes": 4 * blocks}]}
    return result


@pytest.mark.parametrize(("gap", "stride", "local_row", "should_match"), [
    (4, 16, 24, True), (5, 16, 24, False), (4, 12, 24, False), (4, 16, 25, False),
])
def test_command_grouping_respects_exact_host_ranges_and_local_destinations(gap, stride, local_row, should_match):
    candidate = _lift([_strided_load(0, 128, 16),
                       _strided_load(1, 128 + gap, local_row, stride=stride),
                       _event(2, read=True, row=16), _event(3, read=True, row=local_row)])
    expert = _lift([_strided_load(0, 1024, 40, blocks=4),
                    _event(1, read=True, row=40), _event(2, read=True, row=48)], address=1024)
    for lifted in (candidate, expert):
        lifted["program"]["buffers"]["weight"]["bytes"] = 64
    proposals = [row for row in compare(candidate, expert)["opportunities"] if row["kind"] == "group_transfers"]
    assert bool(proposals) == should_match
    if proposals:
        assert proposals[0]["requested_bytes"] == 32
        assert proposals[0]["logical_ranges"] == tuple(("weight", lo, lo + 8) for lo in (0, 16, 32, 48))


def test_sliding_reload_has_exact_overlapping_rows_and_refuses_opaque_writer():
    candidate = _lift([_strided_load(0, 128, 16), _event(1, read=True),
                       _event(2), _strided_load(3, 144, 16), _event(4, read=True)])
    candidate["program"]["buffers"]["weight"]["bytes"] = 80
    before = {row["kind"]: row for row in analyze(candidate)["observations"]}
    report = before["sliding_window_reload"]
    assert report["shared_host_ranges"] == [[144, 148], [160, 164], [176, 180]]
    candidate["events"][2]["effects"] = {"unknown": "unmodeled store"}
    assert not analyze(candidate)["observations"]


def test_staging_stays_a_hypothesis_until_compiler_proves_matching_consumers():
    candidate = _lift([_strided_load(0, 128, 16), _event(1, read=True),
                       _strided_load(2, 144, 16), _event(3, read=True)])
    candidate["program"]["buffers"]["weight"]["bytes"] = 96
    expert = _lift([_strided_load(0, 1024, 40), _event(1, read=True, row=40),
                    _strided_load(2, 1040, 64), _event(3, read=True, row=64),
                    _strided_load(4, 1056, 88), _event(5, read=True, row=88)], address=1024)
    expert["program"]["buffers"]["weight"]["bytes"] = 96
    result = compare(candidate, expert)
    [hypothesis] = result["opportunities"]
    assert hypothesis["kind"] == "inspect_rolling_window"
    assert hypothesis["status"] == "hypothesis"


@pytest.mark.parametrize("wait_channel", [2, 3])
def test_async_copy_needs_its_own_wait_before_a_consumer(wait_channel):
    issued = _event(0, load=True)
    issued["effects"]["issues"] = 2
    waited = _event(2)
    waited["effects"]["completes"] = wait_channel
    candidate = _lift([issued, _event(1, read=True), waited, _event(3, read=True)])
    observations = analyze(candidate)["observations"]
    if wait_channel == 2:
        report, = observations
        assert report["kind"] == "completed_transfer"
        assert report["loads"] == [0] and report["completion_events"] == [2] and report["consumers"] == [3]
    else:
        assert not observations


def test_lifted_hardware_loop_is_reported_without_inventing_internal_retirement():
    lifted = _lift([])
    lifted["hardware_loops"] = [{
        "event": 3, "pc": 16, "command": "LOOP", "slot": 1, "configured_by": {"CONFIG": 8}, "shape": {"K": 4},
        "flags": {"reuse": 1}, "unknown": {"A": "not configured"}, "unrolls_to": {"MOVE": None, "COMPUTE": 4},
        "derived_from": "example-hardware.scala",
    }]
    result = analyze(lifted)
    assert not result["observations"]
    operation, = result["hardware_loop_launches"]
    assert operation["unknown"] == {"A": "not configured"}
    assert operation["unrolls_to"] == {"MOVE": None, "COMPUTE": 4}
