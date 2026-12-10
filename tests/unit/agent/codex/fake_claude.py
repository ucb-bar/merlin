"""A stand-in for ``claude -p --output-format stream-json``: prints a scripted stream for a scenario.

FAKE_CLAUDE_SCENARIO picks the stream; FAKE_CLAUDE_LOG receives argv, stdin and the environment keys.
The ``ok`` scenario also leaves the zero-byte mount points Claude Code's sandbox creates.
"""

import json
import os
import sys
from pathlib import Path

scenario = os.environ.get("FAKE_CLAUDE_SCENARIO", "ok")
argv = sys.argv[1:]
prompt = sys.stdin.read()
with open(os.environ["FAKE_CLAUDE_LOG"], "a") as log:
    log.write(json.dumps({"argv": argv, "stdin": prompt, "env": sorted(os.environ)}) + "\n")

session = argv[argv.index("--resume") + 1] if "--resume" in argv else "sess-1"
total = 2 if "--resume" in argv else 1


def emit(message):
    print(json.dumps(message), flush=True)


def usage(n):
    return {"claude-sonnet-5-5": {"inputTokens": 10 * n, "outputTokens": 50 * n, "cacheReadInputTokens": 900 * n,
                                  "cacheCreationInputTokens": 90 * n, "thinkingTokens": 20 * n}}


emit({"type": "system", "subtype": "init", "session_id": session, "model": "claude-sonnet-5-5",
      "tools": ["Bash", "Read", "mcp__merlin__oot_run"], "mcp_servers": [{"name": "merlin", "status": "connected"}]})
if scenario == "quota":
    emit({"type": "assistant", "session_id": session, "parent_tool_use_id": None, "error": "rate_limit",
          "message": {"id": "m0", "content": [{"type": "text", "text": "You've hit your session limit · resets 5am"}]}})
    emit({"type": "result", "subtype": "success", "is_error": True, "session_id": session,
          "result": "You've hit your session limit · resets 5am", "modelUsage": {}})
    sys.exit(1)
if scenario == "rate":
    emit({"type": "result", "subtype": "error_during_execution", "is_error": True, "session_id": session,
          "errors": ["API Error: Request rejected (429)"], "api_error_status": 429})
    sys.exit(1)

for stub in (".env", ".gitmodules", "package.json"):
    Path(stub).touch()
Path("node_modules/.bin").mkdir(parents=True, exist_ok=True)
Path("kernel.py").write_text("# edited\n")
emit({"type": "assistant", "session_id": session, "parent_tool_use_id": None, "message": {"id": "m1", "content": [
    {"type": "thinking", "thinking": "plan"},
    {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest -q"}},
    {"type": "tool_use", "id": "t2", "name": "Write", "input": {"file_path": "kernel.py", "content": "x"}},
    {"type": "tool_use", "id": "t3", "name": "mcp__merlin__oot_run", "input": {"count": 2}},
    {"type": "tool_use", "id": "t4", "name": "Task", "input": {"prompt": "check"}}]}})
emit({"type": "user", "session_id": session, "parent_tool_use_id": None, "message": {"content": [
    {"type": "tool_result", "tool_use_id": "t1", "content": "1 passed", "is_error": False},
    {"type": "tool_result", "tool_use_id": "t2", "content": [{"type": "text", "text": "File created"}]},
    {"type": "tool_result", "tool_use_id": "t3", "content": "ok", "is_error": True},
    {"type": "tool_result", "tool_use_id": "t4", "content": "fine"}]}})
emit({"type": "assistant", "session_id": session, "parent_tool_use_id": "t4", "message": {"id": "m2", "content": [
    {"type": "tool_use", "id": "h1", "name": "Bash", "input": {"command": "ls"}}]}})
emit({"type": "user", "session_id": session, "parent_tool_use_id": "t4", "message": {"content": [
    {"type": "tool_result", "tool_use_id": "h1", "content": "kernel.py"}]}})
emit({"type": "assistant", "session_id": session, "parent_tool_use_id": None,
      "message": {"id": "m3", "content": [{"type": "text", "text": "done"}]}})
result = {"type": "result", "subtype": "success", "is_error": False, "session_id": session, "result": "done",
          "modelUsage": usage(total), "total_cost_usd": 0.5}
if "--json-schema" in argv:
    result["structured_output"] = {"status": "continue"}
emit(result)
