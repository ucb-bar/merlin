"""Stand-in for ``claude -p --output-format stream-json``. The name of the working directory selects the behaviour."""

import json
import os
import sys
import time


def emit(kind, **fields):
    print(json.dumps({"type": kind, "session_id": "session-1", **fields}), flush=True)


def tool(id, name, output, **args):
    emit("assistant", message={"id": "m", "content": [{"type": "tool_use", "id": id, "name": name, "input": args}]})
    emit("user", message={"content": [{"type": "tool_result", "tool_use_id": id, "content": output}]})


def main():
    sys.stdin.read()
    scenario = os.path.basename(os.getcwd())
    if scenario == "crash":
        sys.exit("not logged in")
    emit("system", subtype="init")
    if scenario == "quota":
        emit("rate_limit_event", rate_limit_info={"status": "rejected"})
        emit("result", is_error=True, result="You've hit your limit")
        return
    tool("t1", "Bash", "a.py", command="ls")
    tool("t2", "Edit", "ok", file_path="a.py")
    tool("t3", "mcp__merlin__oot_run", [{"type": "text", "text": "passed"}], count=2)
    if scenario == "hang":
        time.sleep(60)
    model = {"inputTokens": 10, "cacheCreationInputTokens": 90, "cacheReadInputTokens": 900, "outputTokens": 200}
    emit("result", is_error=False, result="text", structured_output={"status": "done"}, modelUsage={"m": model})


main()
