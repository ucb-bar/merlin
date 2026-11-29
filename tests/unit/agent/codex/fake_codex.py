"""Stand-in for the ``codex`` binary that speaks ``codex exec --json``.

FAKE_CODEX_SCENARIO selects the behaviour; FAKE_CODEX_LOG receives argv and stdin.
"""

import json
import os
import sys
import time


def emit(obj):
    print(json.dumps(obj), flush=True)


def main():
    argv = sys.argv[1:]
    prompt = sys.stdin.read()
    log = os.environ.get("FAKE_CODEX_LOG")
    if log:
        with open(log, "a") as f:
            f.write(json.dumps({"argv": argv, "stdin": prompt}) + "\n")
    scenario = os.environ.get("FAKE_CODEX_SCENARIO", "ok")
    resumed = "resume" in argv
    thread = argv[-2] if resumed else "thread-1"
    out = argv[argv.index("-o") + 1]

    if scenario == "crash":
        print("error: not logged in", file=sys.stderr)
        sys.exit(1)
    emit({"type": "thread.started", "thread_id": thread})
    emit({"type": "turn.started"})
    if scenario == "rate":
        emit({"type": "error", "message": "429 Too Many Requests: rate limit reached"})
        emit({"type": "turn.failed", "error": {"message": "rate limit reached"}})
        sys.exit(1)
    if scenario == "hang":
        emit({"type": "item.started", "item": {"id": "i0", "type": "command_execution", "command": "sleep 60"}})
        time.sleep(60)
    emit(
        {
            "type": "item.completed",
            "item": {
                "id": "i1",
                "type": "command_execution",
                "command": "cat kernel.py",
                "aggregated_output": "x" * 50,
                "exit_code": 0,
                "status": "completed",
            },
        }
    )
    with open("kernel.py", "w") as f:
        f.write("# edited\n")
    emit(
        {
            "type": "item.completed",
            "item": {
                "id": "i2",
                "type": "file_change",
                "changes": [{"path": "kernel.py", "kind": "update"}],
                "status": "completed",
            },
        }
    )
    report = {"status": "continue", "summary": "edited kernel", "next_steps": []}
    emit({"type": "item.completed", "item": {"id": "i3", "type": "agent_message", "text": json.dumps(report)}})
    with open(out, "w") as f:
        f.write(json.dumps(report))
    # Like the real CLI, a resumed thread reports its running total (here: two turns).
    k = 2 if resumed else 1
    emit(
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 1000 * k,
                "cached_input_tokens": 600 * k,
                "output_tokens": 200 * k,
                "reasoning_output_tokens": 50 * k,
            },
        }
    )


if __name__ == "__main__":
    main()
