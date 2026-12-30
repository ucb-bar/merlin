"""A local stand-in for the model behind Claude Code that asks for one shell command and then ends the turn.

Claude Code has no command that runs its sandbox alone. With this server as its model, the real program sets up the
real sandbox, and the turn costs no tokens.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _reply(request: dict, command: str) -> Iterator[tuple[str, dict]]:
    asked = "tool_result" in json.dumps(request["messages"])
    block = {"type": "text", "text": ""} if asked else {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {}}
    delta = ({"type": "text_delta", "text": "done"} if asked
             else {"type": "input_json_delta", "partial_json": json.dumps({"command": command})})
    yield "message_start", {"message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": request["model"], "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0},
    }}  # fmt: skip
    yield "content_block_start", {"index": 0, "content_block": block}
    yield "content_block_delta", {"index": 0, "delta": delta}
    yield "content_block_stop", {"index": 0}
    yield "message_delta", {"delta": {"stop_reason": "end_turn" if asked else "tool_use", "stop_sequence": None},
                            "usage": {"output_tokens": 0}}  # fmt: skip
    yield "message_stop", {}


@contextmanager
def model_asking_for(command: str) -> Iterator[str]:
    """The base URL of a server whose model runs ``command``."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for name, data in _reply(request, command):
                self.wfile.write(f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n".encode())

        def log_message(self, *_args) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
