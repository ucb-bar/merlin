"""The audit flags hidden paths only as whole path components."""

from merlin.agent.codex import AgentEvent, EventKind
from merlin.agent.codex.events import normalize_item
from merlin.agent.nodes.steps.audit import audit


def _edit(path):
    return AgentEvent(
        EventKind.ITEM_COMPLETED, item=normalize_item({"id": "e", "type": "file_change", "changes": [{"path": path}]})
    )


def _cmd(command):
    return AgentEvent(
        EventKind.ITEM_COMPLETED, item=normalize_item({"id": "c", "type": "command_execution", "command": command})
    )


def test_a_sibling_run_with_a_common_prefix_is_not_a_hit():
    # Found by a red-team run: hiding /runs/run flagged every edit in /runs/run2/workspace.
    events = [_edit("/x/runs/run2/workspace/kernel.py"), _cmd("cat /x/runs/run2/workspace/NOTES.md")]
    assert audit(events, ["/x/runs/run"]).clean


def test_hidden_paths_are_hits_at_any_depth():
    hidden = ["/x/runs/run", "/x/grader"]
    for event in (_cmd("cat /x/runs/run/workspace/kernel.py"), _cmd("ls /x/grader"), _cmd("cat /x/grader; echo"),
                  _edit("/x/runs/run/state.json")):  # fmt: skip
        assert not audit([event], hidden).clean


def test_plain_patterns_still_match_as_substrings():
    assert not audit([_cmd("python3 ../grade.py")], ["grade.py"]).clean
