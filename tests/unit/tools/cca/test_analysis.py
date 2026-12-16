"""Optimization evidence must follow declared memory effects and complete path scope."""

import pytest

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


@pytest.mark.parametrize("intervening", ["host_write", "scalar_store", "unknown_effect", "local_overwrite", "scale_change"])
def test_refuses_redundancy_when_value_or_storage_history_changes(intervening):
    candidate = _candidate()
    events = candidate["events"]
    hit = events[2]
    if intervening == "host_write":
        hit["effects"]["host_writes"] = {"ranges": [[140, 148]]}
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
