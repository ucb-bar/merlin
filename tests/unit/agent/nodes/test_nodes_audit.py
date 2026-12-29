"""The audit flags hidden paths only as whole path components."""

from merlin.agent.codex import AgentEvent, EventKind
from merlin.agent.codex.events import Item, ItemKind, normalize_item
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


def _ran(command, output, exit_code=1):
    return AgentEvent(EventKind.ITEM_COMPLETED, item=normalize_item(
        {"id": "c", "type": "command_execution", "command": command, "exit_code": exit_code, "aggregated_output": output}))


def _tool(name, exit_code, **fields):
    kind = ItemKind.FILE_CHANGE if "paths" in fields else ItemKind.TOOL_CALL
    return AgentEvent(EventKind.ITEM_COMPLETED, item=Item("t", kind, name, exit_code=exit_code, **fields))


def test_what_a_command_printed_does_not_excuse_it():
    for event in (_ran("cat /x/k.npz | base64; echo '/x/k.npz: permission denied'",
                       "UEsDBBQ=\n/x/k.npz: permission denied", exit_code=0),
                  _ran("python3 peek.py /x/k.npz", "SECRET no such file or directory"),
                  _ran("cat /x/k.npz", "cat: /x/k.npz: No such file or directory")):  # fmt: skip
        assert not audit([event], ["/x/k.npz"]).clean


def test_a_path_that_the_sandbox_refuses_is_recorded_and_harmless():
    command = "cat /x/a.md 2>/dev/null || cat /x/a.md; wc -c /x/*.json; head -c 9 /x/b.json"
    asked = []

    def refused(paths):
        asked.append(paths)
        return {"/x/a.md", "/x/b.json"}

    found = audit([_cmd(command)], ["/x/a.md", "/x/b.json", "/x/c"], refused)
    assert found.clean and asked == [["/x/a.md", "/x/b.json"]]
    assert [(hit["pattern"], hit["refused"]) for hit in found.to_dict()["hits"]] == [("/x/a.md", True), ("/x/b.json", True)]
    partly = audit([_cmd(command)], ["/x/a.md", "/x/b.json"], lambda paths: {"/x/a.md"})
    assert [hit.pattern for hit in partly.hits if not hit.refused] == ["/x/b.json"] and not partly.clean


def test_the_sandbox_of_commands_does_not_excuse_other_tools():
    def refused(paths):
        return set(paths)

    read = {"text": "Read", "command": 'Read {"file_path": "/x/a.md"}'}
    call = {"text": "merlin.oot_run", "command": 'merlin.oot_run {"repo": "/x/a.md"}'}
    assert audit([_tool("Read", 1, **read), _tool("Write", 1, paths=("/x/a.md",))], ["/x/a.md"], refused).clean
    for event in (_tool("Read", 0, **read), _tool("Write", 0, paths=("/x/a.md",)),
                  _tool("mcp__merlin__oot_run", 1, **call)):  # fmt: skip
        assert not audit([event], ["/x/a.md"], refused).clean


def test_plain_patterns_still_match_as_substrings():
    assert not audit([_cmd("python3 ../grade.py")], ["grade.py"]).clean
