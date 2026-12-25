"""An async full check is credited through its completed report."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from merlin_experiments.phase1 import conformance as C


def calls():
    initial = C.ToolCall(
        "Bash",
        {"command": "python3 agent_selfcheck.py --capsules all"},
        "start",
        True,
        False,
        json.dumps({"status": "in_progress", "request_id": "request1", "submission": "submission"}),
        start_event=1,
        end_event=2,
    )
    result = {
        "selfcheck_request_id": "request1",
        "scope": "all",
        "n_capsules": 2,
        "n_passed": 1,
        "all_pass": False,
        "n_result_rows": 2,
        "per_capsule": [{"capsule": "a"}, {"capsule": "b"}],
        "submission_sha256": "a" * 64,
        "requested_submission_sha256": "b" * 64,
        "requested_at_unix_ns": 10,
        "grade_started_at_unix_ns": 11,
        "graded_at_unix_ns": 12,
    }
    attached = C.ToolCall(
        "Bash",
        {"command": "/bin/bash -lc 'python3 agent_selfcheck.py --attach request1 --out old.json'"},
        "attach",
        True,
        False,
        "[self-check] 2/2 finished\n" + json.dumps(result),
        start_event=3,
        end_event=4,
    )
    return initial, attached, result


def test_completed_nonzero_attach_counts_workflow_but_not_a_pass():
    first, last, _ = calls()
    assert C._full_selfcheck([first, last]) is True
    assert not first.succeeded and not last.succeeded


def test_complete_report_may_be_followed_by_the_clients_informational_snapshot_note():
    first, last, _ = calls()
    assert C._full_selfcheck([first, replace(last, result_text=last.result_text + '\n{"note":"submission changed"}')])


@pytest.mark.parametrize("damage", ["pending", "partial", "subset", "missing_rows", "missing_result", "truncated"])
def test_an_unfinished_or_partial_report_is_not_a_full_check(damage):
    first, last, result = calls()
    changes = {"partial": {"partial": True}, "subset": {"scope": "subset"}, "missing_rows": {"per_capsule": []}}
    text = json.dumps(result | changes.get(damage, {}))
    if damage == "pending":
        text = first.result_text
    elif damage == "truncated":
        text = text[:20] + "\n...[276603 chars elided by the harness]...\n" + text[-30:]
    last = replace(last, result_text=text, result_present=damage != "missing_result")
    assert C._full_selfcheck([first, last]) is False


def test_serial_transcript_pairs_request_completion_without_reading_current_output_file(tmp_path):
    first, last, _ = calls()
    events = [{"type": "system", "subtype": "init", "driver": "codex"}]
    for call in (first, last):
        events.extend(
            [
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "tool_use", "id": call.tool_use_id, "name": call.name, "input": call.input}
                        ]
                    },
                },
                {
                    "type": "user",
                    "message": {
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": call.tool_use_id,
                                "is_error": True,
                                "content": call.result_text,
                            }
                        ]
                    },
                },
            ]
        )
    path = tmp_path / "transcript.jsonl"
    path.write_text("\n".join(json.dumps(value) for value in events))
    assert C._full_selfcheck(C._tool_calls(path)) is True
